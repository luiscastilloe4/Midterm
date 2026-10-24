"""E5: planificación en tiempo real con límite de espera (simulador).

- Barrido de tasa de llegada para dos workloads: sesiones (preguntas sobre
  un documento llegan seguidas) y Poisson (llegadas sin localidad).
- Barrido del límite de espera W y de los parámetros Δ (ventana) y h (urgencia).
3 semillas por configuración. Tiempos de servicio provisionales (ServiceModel).
"""
import csv
import sys

from src.schedulers import DFSEDF, DFSEDFReplan, FCFS, KLPM, LPM
from src.simulator import simulate
from src.workload import add_poisson_arrivals, add_session_arrivals, synthetic_prompts

N, SEEDS = 2000, (0, 1, 2)


def workload(kind, rate, w, seed):
    reqs = synthetic_prompts(N, 10, n_instr=3, seed=seed)
    if kind == "sesiones":
        return add_session_arrivals(reqs, rate / 10, 1.0, w, seed=seed)
    return add_poisson_arrivals(reqs, rate, w, seed=seed)


def policies():
    return [FCFS(), LPM(), KLPM(2), KLPM(4), DFSEDF(0.5, 1.0),
            DFSEDFReplan(0.0), DFSEDFReplan(0.5), DFSEDFReplan(1.0)]


def run(rows, exp, kind, rate, w, pols):
    for seed in SEEDS:
        reqs = workload(kind, rate, w, seed)
        for pol in pols:
            s = simulate(reqs, pol).summary()
            rows.append({"experimento": exp, "workload": kind, "tasa": rate, "W": w, "semilla": seed, **s})
    print(exp, kind, rate, w, flush=True)


rows = []
for rate in (1.0, 1.5, 2.0, 2.5, 3.0):
    run(rows, "tasa", "sesiones", rate, 5.0, policies())
for rate in (1.0, 1.25, 1.5, 1.75):
    run(rows, "tasa", "poisson", rate, 5.0, policies())
for w in (2.0, 10.0):
    run(rows, "limite", "sesiones", 2.0, w, policies())
for d in (0.0, 0.25, 1.0, 2.0):
    run(rows, "ventana", "sesiones", 2.0, 5.0, [DFSEDF(d, 1.0)])
for h in (0.25, 2.0):
    run(rows, "urgencia", "sesiones", 2.0, 5.0, [DFSEDFReplan(h)])

with open("results/e5_tiempo_real.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)
print("listo", len(rows))
