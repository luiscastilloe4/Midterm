"""Pruebas de DFS-EDF-R: Lema 1, invariantes I1-I3 y garantías del póster.

- Lema 1: con prompts libres de prefijos, el primer elemento del DFS que
  entra por la rama de la caché tiene el mayor LCP con la caché.
- Caso límite: si un prompt es prefijo de otro, el lema deja de valer
  (por eso el supuesto), pero la política no falla porque calcula el LCP
  directamente.
- I1: mientras alguna petición pueda cumplir, no se atiende una que no.
- I2: cada petición se atiende exactamente una vez (las infactibles se
  aplazan, no se eliminan).
- I3: mismo input, mismo orden.
- Batch (W = inf): DFS-EDF-R = LPM y alcanza el mínimo de tokens del trie.
- EDF clásico = FCFS cuando todas las peticiones tienen el mismo W.
"""
import numpy as np

from experiments.e7_clasico_escala import EDF
from src.cost import EMPTY, ServiceModel
from src.schedulers import FCFS, LPM, DFSEDFReplan
from src.simulator import simulate
from src.trie import RadixTrie, lcp
from src.workload import (Request, add_poisson_arrivals, add_session_arrivals,
                          synthetic_prompts)

A = lambda *x: np.array(x, dtype=np.uint32)
SVC = ServiceModel()            # 2,000 tokens/s y 0.02 s fijos (los del simulador)


def small(n=200, seed=0):
    return synthetic_prompts(n, 10, n_instr=3, len_instr=30, len_doc=100, len_q=4, seed=seed)


def build(prompts):
    t = RadixTrie()
    for i, p in enumerate(prompts):
        t.insert(p, i)
    return t


# ---------------------------------------------------------------- Lema 1

def test_lemma1_first_dfs_element_has_max_lcp():
    """Prompts del mismo largo y distintos = libres de prefijos."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        n, length = int(rng.integers(2, 12)), int(rng.integers(2, 7))
        prompts = {tuple(rng.integers(1, 4, length)) for _ in range(n)}
        prompts = [np.array(p, dtype=np.uint32) for p in prompts]
        cache = rng.integers(1, 4, int(rng.integers(0, 9))).astype(np.uint32)
        first = build(prompts).dfs_order(cache)[0]
        assert lcp(cache, prompts[first]) == max(lcp(cache, p) for p in prompts)


def test_lemma1_needs_prefix_free_prompts():
    """Contraejemplo: caché ABCD, cola {AB, ABCDE}. El DFS sale por AB
    (LCP 2) aunque ABCDE comparte 4; DFS-EDF-R no depende del trie y elige
    ABCDE."""
    cache = A(1, 2, 3, 4)
    prompts = [A(1, 2), A(1, 2, 3, 4, 5)]
    assert build(prompts).dfs_order(cache)[0] == 0
    pending = {i: Request(i, p, 0.0, float("inf")) for i, p in enumerate(prompts)}
    assert DFSEDFReplan(0.0).pick(pending, cache, 0.0) == 1
    assert LPM().pick(pending, cache, 0.0) == 1


# ---------------------------------------------------------- I1 y holgura

def test_feasible_request_beats_infeasible_reuse():
    """I1: la petición que comparte todo con la caché ya no llega; la que
    no comparte nada todavía puede llegar. DFS-EDF-R manda la factible;
    LPM manda la de mayor prefijo."""
    cache = A(*range(1, 101))
    late = Request(0, A(*range(1, 101), 500), arrival=0.0, deadline=0.5)
    fresh = Request(1, A(*range(200, 300)), arrival=0.5, deadline=10.0)
    pending = {0: late, 1: fresh}
    assert DFSEDFReplan(0.0).pick(pending, cache, now=1.0) == 1
    assert LPM().pick(pending, cache, now=1.0) == 0


def test_slack_counts_only_recomputed_tokens():
    """La holgura usa los tokens que hay que recalcular, no el largo total:
    un prompt largo casi todo en caché es factible; uno igual de largo sin
    prefijo común no lo es."""
    cache = A(*range(1, 4001))
    cached = Request(0, A(*range(1, 4001), 9), arrival=0.0, deadline=0.1)
    cold = Request(1, A(*range(5000, 9001)), arrival=0.0, deadline=0.1)
    assert SVC.prefill_time(1) <= 0.1 < SVC.prefill_time(4001)
    assert DFSEDFReplan(0.0, SVC).pick({1: cold, 0: cached}, cache, 0.0) == 0


def test_urgency_branch_serves_earliest_deadline():
    """Con h > 0, entre factibles con holgura < h se manda la de plazo más
    cercano (EDF), aunque otra comparta más con la caché."""
    svc = ServiceModel(prefill_tps=10.0, overhead_s=0.0)
    cache = A(5, 5)
    reuse = Request(0, A(5, 5, 1), arrival=0.0, deadline=50.0)
    urgent = Request(1, A(1, 1), arrival=0.0, deadline=0.5)     # holgura 0.3
    pending = {0: reuse, 1: urgent}
    assert DFSEDFReplan(h=1.0, service=svc).pick(pending, cache, 0.0) == 1
    assert DFSEDFReplan(h=0.0, service=svc).pick(pending, cache, 0.0) == 0


# ------------------------------------------------------------------- I2

def test_infeasible_requests_are_deferred_not_deleted():
    """Si ninguna puede cumplir, se atiende la de mayor prefijo; nadie se
    descarta."""
    cache = A(1, 2, 3)
    pending = {0: Request(0, A(9, 9), 0.0, 0.0), 1: Request(1, A(1, 2, 7), 0.0, 0.0)}
    assert DFSEDFReplan(0.0).pick(pending, cache, now=5.0) == 1


def test_every_request_served_exactly_once_under_overload():
    reqs = add_poisson_arrivals(small(400), rate=40.0, wait_limit=0.5, seed=1)
    res = simulate(reqs, DFSEDFReplan(0.0))
    assert sorted(res.order) == list(range(len(reqs)))
    assert not res.met.all()          # hubo sobrecarga: hubo infactibles


# ------------------------------------------------------------------- I3

def test_dfs_edf_r_is_deterministic():
    for seed in range(3):
        a = simulate(add_session_arrivals(small(seed=seed), 0.3, 1.0, 5.0, seed), DFSEDFReplan(0.0))
        b = simulate(add_session_arrivals(small(seed=seed), 0.3, 1.0, 5.0, seed), DFSEDFReplan(0.0))
        assert a.order == b.order and np.array_equal(a.ttft, b.ttft)


# ----------------------------------------------------- batch y clásico

def test_batch_reduces_to_lpm_and_reaches_trie_minimum():
    """Todas disponibles en t = 0 y W = inf: DFS-EDF-R hace lo mismo que LPM
    y recalcula exactamente los tokens de las aristas del trie (el mínimo)."""
    for seed in range(3):
        reqs = small(120, seed)
        for r in reqs:
            r.arrival, r.deadline = 0.0, float("inf")
        ours, lpm = simulate(reqs, DFSEDFReplan(0.0)), simulate(reqs, LPM())
        assert ours.order == lpm.order
        assert int(ours.recomputed.sum()) == build([r.tokens for r in reqs]).edge_tokens()


def test_edf_equals_fcfs_with_uniform_limit():
    reqs = add_poisson_arrivals(small(300), rate=3.0, wait_limit=5.0, seed=2)
    assert simulate(reqs, EDF()).order == simulate(reqs, FCFS()).order


def test_empty_cache_has_no_reuse():
    assert lcp(EMPTY, A(1, 2, 3)) == 0
