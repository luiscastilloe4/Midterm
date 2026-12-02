"""E6: costo computacional de una decisión de DFS-EDF-R (y de LPM).

Comprueba con mediciones la cota O(P·L) por decisión:
  - barrido de P (peticiones pendientes) con L fijo = 1,320 tokens;
  - barrido de L (largo del prompt) con P fijo = 500.
Además instrumenta el escenario de E5 (sesiones, 2 pet/s, W = 5 s) para
medir el tamaño real de la cola y comparar el tiempo de planificar contra
el tiempo de prefill que simula el modelo de servicio.

Correr desde la raíz del repo:  python -m experiments.e6_costo_planificador
"""
import csv
import statistics
import time

import numpy as np

from src.schedulers import LPM, DFSEDFReplan
from src.simulator import simulate
from src.workload import add_poisson_arrivals, add_session_arrivals, synthetic_prompts


def pending_set(P, len_doc, seed=0):
    """P peticiones pendientes, todas factibles (plazo lejano): el peor caso
    es el mismo porque la política revisa la cola completa en cada envío."""
    reqs = synthetic_prompts(P + 1, 10, n_instr=3, len_doc=len_doc, seed=seed)
    cache = reqs[-1].tokens
    pending = {}
    for r in reqs[:-1]:
        r.arrival, r.deadline = 0.0, 1e9
        pending[r.rid] = r
    return pending, cache


def time_pick(policy, pending, cache, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        policy.pick(pending, cache, 0.0)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    rows = []
    pols = [DFSEDFReplan(0.0), LPM()]
    # Barrido de P con L = 300 + 1000 + 20 = 1,320 tokens.
    for P in (10, 30, 100, 300, 1000, 3000):
        pending, cache = pending_set(P, 1000)
        for pol in pols:
            t = time_pick(pol, pending, cache, reps=31 if P <= 1000 else 11)
            rows.append({"barrido": "P", "P": P, "L": 1320, "politica": pol.name,
                         "ms_por_decision": round(1000 * t, 4),
                         "us_por_peticion": round(1e6 * t / P, 3)})
            print(rows[-1], flush=True)
    # Barrido de L con P = 500.
    for len_doc in (340, 1000, 2320, 4960, 10240):
        L = 300 + len_doc + 20
        pending, cache = pending_set(500, len_doc)
        for pol in pols:
            t = time_pick(pol, pending, cache, reps=31)
            rows.append({"barrido": "L", "P": 500, "L": L, "politica": pol.name,
                         "ms_por_decision": round(1000 * t, 4),
                         "us_por_peticion": round(1e6 * t / 500, 3)})
            print(rows[-1], flush=True)
    with open("results/e6_costo_decision.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    # Escenario real de E5: tamaño de cola y costo de planificar.
    class Timed:
        def __init__(self, inner):
            self.inner, self.name = inner, inner.name
            self.sizes, self.secs = [], []

        def reset(self):
            self.inner.reset()

        def pick(self, pending, cache, now):
            t0 = time.perf_counter()
            out = self.inner.pick(pending, cache, now)
            self.secs.append(time.perf_counter() - t0)
            self.sizes.append(len(pending))
            return out

    rows2 = []
    for kind, rate in (("sesiones", 2.0), ("poisson", 1.75)):
        for seed in (0, 1, 2):
            reqs = synthetic_prompts(2000, 10, n_instr=3, seed=seed)
            if kind == "sesiones":
                reqs = add_session_arrivals(reqs, rate / 10, 1.0, 5.0, seed=seed)
            else:
                reqs = add_poisson_arrivals(reqs, rate, 5.0, seed=seed)
            pol = Timed(DFSEDFReplan(0.0))
            res = simulate(reqs, pol)
            sizes, secs = np.array(pol.sizes), np.array(pol.secs)
            # Tiempo simulado de prefill = suma de (c0 + tokens/v) de cada petición.
            prefill_total = 0.02 * len(res.order) + res.recomputed.sum() / 2000.0
            rows2.append({"workload": kind, "tasa": rate, "semilla": seed,
                          "cola_p50": float(np.percentile(sizes, 50)),
                          "cola_p99": float(np.percentile(sizes, 99)),
                          "cola_max": int(sizes.max()),
                          "ms_decision_p50": round(1000 * float(np.percentile(secs, 50)), 4),
                          "ms_decision_p99": round(1000 * float(np.percentile(secs, 99)), 4),
                          "planificar_s": round(float(secs.sum()), 3),
                          "prefill_simulado_s": round(float(prefill_total), 1),
                          "overhead_pct": round(100 * float(secs.sum()) / float(prefill_total), 3)})
            print(rows2[-1], flush=True)
    with open("results/e6_cola_e5.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows2[0].keys())
        w.writeheader()
        w.writerows(rows2)


if __name__ == "__main__":
    main()
