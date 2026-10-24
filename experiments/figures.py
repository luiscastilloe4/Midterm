"""Genera las figuras y tablas del paper a partir de los CSV de results/."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# Fig. 2: ahorro en lote contra preguntas por documento (n = 10,000).
e1 = [r for r in read("results/e1_ahorro.csv") if r["n"] == "10000"]
qs = ["1", "10", "100"]
get = lambda instr, col: [float(next(r[col] for r in e1 if r["q"] == q and r["instrucciones"] == instr)) for q in qs]
x = np.arange(3)
fig, ax = plt.subplots(figsize=(3.4, 1.9))
for off, vals, lab, c in [(-0.27, get("1", "ahorro_dfs_pct"), "DFS, 1 instrucción", "#4a6fa5"),
                          (0.0, get("3", "ahorro_dfs_pct"), "DFS, 3 instrucciones", "#2e8b57"),
                          (0.27, get("3", "ahorro_por_doc_pct"), "Agrupar por documento, 3 instr.", "#c0803a")]:
    b = ax.bar(x + off, vals, 0.25, label=lab, color=c)
    ax.bar_label(b, labels=[f"{abs(v):.0f}" if abs(v) < 0.5 else f"{v:.0f}" for v in vals], fontsize=6.5, padding=1)
ax.set_xticks(x, [f"q = {q}" for q in qs])
ax.set_ylabel("Ahorro vs. llegada (%)")
ax.set_ylim(0, 108)
fig.legend(loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig("results/fig_e1_ahorro.pdf")

# Fig. 3: tiempo real, workload de sesiones, W = 5 s.
e5 = [r for r in read("results/e5_tiempo_real.csv") if r["experimento"] == "tasa"]
show = [("FCFS", "FCFS", "#888888", "o"), ("LPM", "LPM", "#c0803a", "s"), ("2-LPM", "2-LPM", "#b5a642", "^"),
        ("4-LPM", "4-LPM", "#8a6d3b", "v"), ("DFS-EDF(d=0.5,h=1.0)", "DFS-EDF ventanas", "#4a6fa5", "D"),
        ("DFS-EDF-R(h=0.0)", "DFS-EDF-R (h = 0)", "#2e8b57", "*")]
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.1), sharex="col")
for col, kind in enumerate(("sesiones", "poisson")):
    for pol, lab, c, m in show:
        agg = defaultdict(list)
        for r in e5:
            if r["workload"] == kind and r["policy"] == pol:
                agg[float(r["tasa"])].append((float(r["pct_en_plazo"]), float(r["tokens_recalculados"]) / 1e6))
        rates = sorted(agg)
        for row, idx in ((0, 0), (1, 1)):
            vals = np.array([[v[idx] for v in agg[t]] for t in rates])
            mean = vals.mean(1)
            err = [mean - vals.min(1), vals.max(1) - mean]
            axes[row, col].errorbar(rates, mean, yerr=err, color=c, marker=m, ms=3, lw=1, capsize=1.5,
                                    label=lab if col == 0 and row == 0 else None)
    axes[0, col].set_title("Sesiones" if kind == "sesiones" else "Poisson sin localidad", fontsize=7.5)
    axes[1, col].set_xlabel("Peticiones por segundo")
axes[0, 0].set_ylabel("% dentro del límite")
axes[1, 0].set_ylabel("Tokens recalc. (M)")
fig.legend(loc="lower center", ncol=3, fontsize=6.2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("results/fig_e5_tiempo_real.pdf")
print("figuras listas")
