"""E7: algoritmo clásico (EDF), escalabilidad en n y determinismo (simulador).

(a) EDF clásico (Kleinberg y Tardos, Sec. 4.2). Con un mismo W para todas las
    peticiones, d_i = a_i + W y EDF es idéntico a FCFS (se verifica). Para que
    sea un rival distinto se usa también un workload con W_i ∈ {2, 5, 10} s.
(b) Escalabilidad: n = 500 a 10,000 peticiones a tasa fija (sesiones, 2 pet/s,
    W = 5 s), 3 semillas; se mide % en plazo, tokens por petición, p99 y el
    tiempo de pared del planificador por decisión.
(c) Determinismo: cada política se corre dos veces sobre el mismo workload
    regenerado desde la semilla y se comparan los órdenes.

Correr desde la raíz del repo:  python -m experiments.e7_clasico_escala
"""
import csv
import time

import numpy as np

from src.schedulers import DFSEDF, DFSEDFReplan, FCFS, KLPM, LPM
from src.simulator import simulate
from src.workload import add_poisson_arrivals, add_session_arrivals, synthetic_prompts


class EDF:
    """Plazo más cercano primero (greedy clásico); empates por llegada."""
    name = "EDF"

    def reset(self):
        pass

    def pick(self, pending, cache, now):
        best, best_d = None, float("inf")
        for rid, r in pending.items():
            if r.deadline < best_d:
                best, best_d = rid, r.deadline
        return best


def workload(kind, rate, n, seed, w=5.0, mixed=False):
    reqs = synthetic_prompts(n, 10, n_instr=3, seed=seed)
    if kind == "sesiones":
        reqs = add_session_arrivals(reqs, rate / 10, 1.0, w, seed=seed)
    else:
        reqs = add_poisson_arrivals(reqs, rate, w, seed=seed)
    if mixed:   # cada petición trae su propio límite: interactiva, normal o diferida
        rng = np.random.default_rng(seed + 3)
        for r, wi in zip(reqs, rng.choice([2.0, 5.0, 10.0], size=len(reqs))):
            r.deadline = r.arrival + float(wi)
    return reqs


def policies():
    return [FCFS(), EDF(), LPM(), KLPM(4), DFSEDF(0.5, 1.0), DFSEDFReplan(0.0)]


def row(exp, kind, rate, n, seed, w, res, secs):
    s = res.summary()
    return {"experimento": exp, "workload": kind, "tasa": rate, "n": n, "W": w, "semilla": seed,
            **s, "tokens_por_peticion": s["tokens_recalculados"] / n,
            "ms_planificar_por_decision": 1000 * secs / n}


def run(pol, reqs):
    t0 = time.perf_counter()
    res = simulate(reqs, pol)
    return res, time.perf_counter() - t0


def main():
    rows, det = [], []
    # (a) EDF clásico: W fijo (EDF = FCFS) y W mixto.
    for mixed in (False, True):
        for kind, rate in (("sesiones", 2.0), ("poisson", 1.75)):
            for seed in (0, 1, 2):
                for pol in policies():
                    res, secs = run(pol, workload(kind, rate, 2000, seed, mixed=mixed))
                    rows.append(row("clasico_W_mixto" if mixed else "clasico_W_5",
                                    kind, rate, 2000, seed, "2/5/10" if mixed else 5.0, res, secs))
                    # (c) determinismo: segunda corrida con el workload regenerado.
                    again, _ = run(pol, workload(kind, rate, 2000, seed, mixed=mixed))
                    det.append({"workload": kind, "W": "mixto" if mixed else 5.0, "semilla": seed,
                                "politica": pol.name, "mismo_orden": res.order == again.order,
                                "mismos_ttft": bool(np.array_equal(res.ttft, again.ttft))})
                if not mixed:
                    a, _ = run(FCFS(), workload(kind, rate, 2000, seed))
                    b, _ = run(EDF(), workload(kind, rate, 2000, seed))
                    assert a.order == b.order, "con W fijo EDF debe coincidir con FCFS"
            print("clasico", mixed, kind, flush=True)
    # (b) escalabilidad en n.
    for n in (500, 1000, 2000, 5000, 10000):
        for seed in (0, 1, 2):
            for pol in (FCFS(), LPM(), KLPM(4), DFSEDFReplan(0.0)):
                res, secs = run(pol, workload("sesiones", 2.0, n, seed))
                rows.append(row("escala", "sesiones", 2.0, n, seed, 5.0, res, secs))
        print("escala", n, flush=True)

    with open("results/e7_clasico_escala.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with open("results/e7_determinismo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=det[0].keys())
        w.writeheader()
        w.writerows(det)
    ok = sum(d["mismo_orden"] and d["mismos_ttft"] for d in det)
    print(f"determinismo: {ok}/{len(det)} corridas repetidas con el mismo orden y TTFT")


if __name__ == "__main__":
    main()
