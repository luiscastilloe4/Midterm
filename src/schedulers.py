"""Políticas de planificación con una sola caché (el último prompt).

Interfaz: pick(pending, cache, now) devuelve
  - un rid para procesar ahora, o
  - un float: esperar hasta ese tiempo (solo DFS-EDF con ventana).
`pending` es un dict rid -> Request en orden de llegada.
Todos los empates se rompen por orden de llegada (deterministas).
"""
from .cost import ServiceModel, recomputed
from .trie import RadixTrie, lcp


class FCFS:
    name = "FCFS"

    def reset(self):
        pass

    def pick(self, pending, cache, now):
        return next(iter(pending))


class LPM:
    """Prefijo más largo primero (política por defecto de SGLang)."""
    name = "LPM"

    def reset(self):
        pass

    def pick(self, pending, cache, now):
        best, best_len = None, -1
        for rid, r in pending.items():      # orden de llegada = desempate
            k = lcp(cache, r.tokens)
            if k > best_len:
                best, best_len = rid, k
        return best


class KLPM:
    """k-LPM de Dexter et al.: 1 paso al más antiguo y k-1 pasos de LPM."""

    def __init__(self, k):
        self.k = k
        self.name = f"{k}-LPM"
        self._lpm = LPM()

    def reset(self):
        self.step = 0

    def pick(self, pending, cache, now):
        use_oldest = self.step % self.k == 0
        self.step += 1
        if use_oldest:
            return next(iter(pending))
        return self._lpm.pick(pending, cache, now)


class DFSEDF:
    """Nuestra política: ventanas en orden DFS con prioridad EDF a urgentes.

    1. Cuando el plan se vacía, se cierra una ventana con todas las
       peticiones pendientes (esperando hasta `delta` s desde la más antigua
       si la cola acaba de llenarse) y se ordenan en DFS del trie, entrando
       primero por la rama que comparte más con la caché.
    2. En cada envío, si alguna petición del plan tiene holgura entre 0 y
       `h` (todavía puede cumplir, pero ya casi no), se manda la de plazo
       más cercano (EDF). Las que ya no pueden cumplir no se adelantan.
    3. Si no hay urgentes, se manda la siguiente del orden DFS.
    Las peticiones que llegan durante un plan esperan a la siguiente
    ventana; eso da justicia entre ventanas, como el paso FCFS de k-LPM.
    """

    def __init__(self, delta=0.0, h=1.0, service=None):
        self.delta, self.h = delta, h
        self.service = service or ServiceModel()
        self.name = f"DFS-EDF(d={delta},h={h})"

    def reset(self):
        self.plan = []          # rids en orden DFS
        self.windows = 0

    def pick(self, pending, cache, now):
        self.plan = [rid for rid in self.plan if rid in pending]
        if not self.plan:
            oldest = pending[next(iter(pending))].arrival
            close = oldest + self.delta
            if now < close:
                return close                    # esperar a que cierre la ventana
            trie = RadixTrie()
            for rid, r in pending.items():
                trie.insert(r.tokens, rid)
            self.plan = trie.dfs_order(cache)
            self.windows += 1
        urgent, urgent_deadline = None, float("inf")
        if self.h > 0:
            for rid in self.plan:
                r = pending[rid]
                est = self.service.prefill_time(recomputed(cache, r.tokens))
                slack = r.deadline - now - est
                if 0 <= slack < self.h and r.deadline < urgent_deadline:
                    urgent, urgent_deadline = rid, r.deadline
        return urgent if urgent is not None else self.plan[0]


class DFSEDFReplan:
    """Variante que replanifica en cada envío (resultado de E5).

    El primer elemento del DFS que entra por la rama de la caché es la
    petición con mayor prefijo común con la caché, así que replanificar en
    cada envío equivale a tomar ese elemento sin reconstruir el trie.
    Sobre eso:
      1. Solo cuentan las peticiones que todavía pueden cumplir su plazo.
      2. Entre ellas, si alguna tiene holgura < h, se manda la de plazo
         más cercano (EDF).
      3. Si no, la de mayor prefijo común (primer elemento del DFS).
      4. Si ninguna puede cumplir, se vacía la cola por prefijo común.
    """

    def __init__(self, h=1.0, service=None):
        self.h = h
        self.service = service or ServiceModel()
        self.name = f"DFS-EDF-R(h={h})"

    def reset(self):
        pass

    def pick(self, pending, cache, now):
        best, best_len = None, -1           # mayor prefijo entre factibles
        any_best, any_len = None, -1        # mayor prefijo entre todas
        urgent, urgent_deadline = None, float("inf")
        for rid, r in pending.items():      # orden de llegada = desempate
            k = lcp(cache, r.tokens)
            if k > any_len:
                any_best, any_len = rid, k
            slack = r.deadline - now - self.service.prefill_time(len(r.tokens) - k)
            if slack < 0:
                continue
            if k > best_len:
                best, best_len = rid, k
            if slack < self.h and r.deadline < urgent_deadline:
                urgent, urgent_deadline = rid, r.deadline
        if urgent is not None:
            return urgent
        return best if best is not None else any_best
