"""Simulador de eventos discretos: un servidor, una caché, sin LLM.

TTFT = espera en cola + tiempo de prefill. Se cumple el plazo si TTFT <= W.
Todo es determinista: mismas peticiones + misma política = mismo resultado.
"""
from dataclasses import dataclass

import numpy as np

from .cost import EMPTY, PriceModel, ServiceModel, recomputed


@dataclass
class Result:
    policy: str
    order: list
    recomputed: np.ndarray   # tokens recalculados por petición (en orden de rid)
    ttft: np.ndarray         # segundos, en orden de rid
    met: np.ndarray          # bool, en orden de rid

    def summary(self, price=None):
        price = price or PriceModel()
        tok = int(self.recomputed.sum())
        return {
            "policy": self.policy,
            "tokens_recalculados": tok,
            "pct_en_plazo": 100.0 * float(self.met.mean()),
            "ttft_p50_s": float(np.percentile(self.ttft, 50)),
            "ttft_p99_s": float(np.percentile(self.ttft, 99)),
            "costo_usd": price.cost(tok),
        }


def simulate(reqs, policy, service=None, wait_limit=None):
    service = service or ServiceModel()
    policy.reset()
    reqs = sorted(reqs, key=lambda r: (r.arrival, r.rid))
    n = len(reqs)
    rec = np.zeros(n, dtype=np.int64)
    ttft = np.zeros(n)
    met = np.zeros(n, dtype=bool)
    order = []
    pending = {}
    nxt, now, cache = 0, 0.0, EMPTY
    while len(order) < n:
        while nxt < n and reqs[nxt].arrival <= now:
            pending[reqs[nxt].rid] = reqs[nxt]
            nxt += 1
        if not pending:
            now = reqs[nxt].arrival
            continue
        choice = policy.pick(pending, cache, now)
        if isinstance(choice, float):           # la política pidió esperar
            # Avanza hasta que cierre la ventana o llegue otra petición.
            now = choice if nxt >= n else min(choice, reqs[nxt].arrival)
            continue
        r = pending.pop(choice)
        k = recomputed(cache, r.tokens)
        first_token = now + service.prefill_time(k)
        rec[r.rid], ttft[r.rid] = k, first_token - r.arrival
        met[r.rid] = first_token <= r.deadline
        order.append(r.rid)
        now = first_token + service.decode_s
        cache = r.tokens
    return Result(policy.name, order, rec, ttft, met)
