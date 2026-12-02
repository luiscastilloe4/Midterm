"""Genera los fragmentos LaTeX del póster que dependen del LLM (E3 y E4).

Uso, desde la raíz del repo y después de `make llm`:
    python -m experiments.poster_tables <carpeta_del_poster>

Lee results/e3_validacion.csv y results/e4_calidad.csv. Si alguno no existe,
escribe los fragmentos con la marca "pending", para que nunca aparezcan
números inventados en el póster.

Escribe en la carpeta del póster:
  llm_macros.tex  estado de cada umbral y constantes calibradas
  llm_table.tex   tabla de recursos medidos, calidad y consistencia por orden
"""
import csv
import os
import statistics
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
E3, E4 = "results/e3_validacion.csv", "results/e4_calidad.csv"
ORDERS = [("llegada", "Arrival order (baseline)"), ("por_documento", "Group by document"),
          ("lexicografico", "Lexicographic sort (classical)"), ("dfs", "Trie DFS = ours in batch")]
PEND = r"\pending{pending}"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def num(x):
    return None if x in ("", "None", None) else float(x)


macros = {"statusTokens": PEND, "statusQuality": PEND, "statusConsistency": PEND,
          "calV": PEND, "calC": PEND, "llmSaving": PEND}
cells = {o: {"tok": "--", "ms": "--", "em": "--", "f1": "--", "agr": "--"} for o, _ in ORDERS}

if os.path.exists(E3):
    rows = read(E3)
    pairs = [(num(r["predichos"]), num(r["prompt_procesados"]), num(r["prompt_ms"])) for r in rows]
    ok = [(p, m, t) for p, m, t in pairs if m is not None]
    err = max(abs(p - m) for p, m, _ in ok)
    macros["statusTokens"] = (r"\met{met}" if err <= 1 else r"\notmet{not met}") + f" (max error {err:.0f} token/request)"
    # Calibración: prompt_ms/1000 = c0 + n/v
    xs = np.array([m for _, m, t in ok if t is not None]); ys = np.array([t / 1000 for _, m, t in ok if t is not None])
    slope, icpt = np.polyfit(xs, ys, 1)
    macros["calV"] = f"{1 / slope:,.0f}"
    macros["calC"] = f"{icpt:.3f}"
    tot = {}
    for o, _ in ORDERS:
        rr = [r for r in rows if r["orden"] == o]
        if rr:
            tok = sum(num(r["prompt_procesados"]) or 0 for r in rr)
            ms = sum(num(r["prompt_ms"]) or 0 for r in rr)
            tot[o] = tok
            cells[o]["tok"] = f"{tok / 1000:,.1f}k"
            cells[o]["ms"] = f"{ms / 1000:,.1f}"
    if "llegada" in tot and "dfs" in tot:
        macros["llmSaving"] = f"{100 * (1 - tot['dfs'] / tot['llegada']):.0f}\\%"

if os.path.exists(E4):
    rows = read(E4)
    em, agr = {}, {}
    for o, _ in ORDERS:
        runs = [r for r in rows if r["orden"] == o and r["corrida"] != "acuerdo"]
        a = [r for r in rows if r["orden"] == o and r["corrida"] == "acuerdo"]
        if runs:
            e = [float(r["em"]) for r in runs]
            f = [float(r["f1"]) for r in runs]
            em[o] = statistics.mean(e)
            sd = statistics.stdev(e) if len(e) > 1 else 0.0
            cells[o]["em"] = f"{em[o]:.1f}$\\pm${sd:.1f}"
            cells[o]["f1"] = f"{statistics.mean(f):.1f}"
        if a:
            agr[o] = float(a[0]["em"])
            cells[o]["agr"] = f"{agr[o]:.1f}\\%"
    if "llegada" in em:
        loss = max(em["llegada"] - v for v in em.values())
        macros["statusQuality"] = (r"\met{met}" if loss <= 1 else r"\notmet{not met}") + f" (max loss {max(loss, 0):.1f} pt)"
    if "llegada" in agr:
        worst = min(agr.values())
        macros["statusConsistency"] = (r"\met{met}" if worst >= agr["llegada"] else r"\notmet{not met}") + \
            f" ({worst:.1f}\\% vs.\\ {agr['llegada']:.1f}\\%)"

with open(os.path.join(OUT, "llm_macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\renewcommand{{\\{k}}}{{{v}}}\n")

with open(os.path.join(OUT, "llm_table.tex"), "w") as f:
    f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
    f.write("\\textbf{Order} & \\textbf{Prefill tok.} & \\textbf{Prefill (s)} & \\textbf{EM} & "
            "\\textbf{F1} & \\textbf{Agree.} \\\\\n\\midrule\n")
    for o, label in ORDERS:
        c = cells[o]
        f.write(f"{label} & {c['tok']} & {c['ms']} & {c['em']} & {c['f1']} & {c['agr']} \\\\\n")
    if not (os.path.exists(E3) and os.path.exists(E4)):
        f.write("\\midrule\n\\multicolumn{6}{c}{\\pending{pending: run make llm, then poster\\_tables.py}} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print("fragmentos escritos en", OUT, "| E3:", os.path.exists(E3), "| E4:", os.path.exists(E4))
