import itertools

import numpy as np

from src.cost import EMPTY, order_cost
from src.trie import RadixTrie, lcp
from src.workload import synthetic_prompts

A = lambda *x: np.array(x, dtype=np.uint32)


def build(prompts):
    t = RadixTrie()
    for i, p in enumerate(prompts):
        t.insert(p, i)
    return t


def test_lcp():
    assert lcp(A(1, 2, 3), A(1, 2, 4)) == 2
    assert lcp(A(1, 2), A(1, 2, 3)) == 2
    assert lcp(EMPTY, A(1)) == 0


def test_dfs_costs_exactly_the_trie_edges():
    for seed in range(5):
        reqs = synthetic_prompts(60, 6, n_instr=3, len_instr=7, len_doc=11, len_q=3, vocab=50, seed=seed)
        prompts = [r.tokens for r in reqs]
        t = build(prompts)
        assert order_cost(t.dfs_order(), prompts) == t.edge_tokens()


def test_dfs_is_optimal_by_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        prompts = [rng.integers(1, 4, rng.integers(1, 5)).astype(np.uint32) for _ in range(6)]
        best = min(order_cost(p, prompts) for p in itertools.permutations(range(6)))
        assert order_cost(build(prompts).dfs_order(), prompts) == best


def test_dfs_matches_lexicographic_sort():
    reqs = synthetic_prompts(200, 10, n_instr=3, len_instr=5, len_doc=8, len_q=2, vocab=40, seed=3)
    prompts = [r.tokens for r in reqs]
    dfs = [tuple(prompts[i]) for i in build(prompts).dfs_order()]
    assert dfs == sorted(tuple(p) for p in prompts)


def test_dfs_starts_at_the_cached_branch():
    prompts = [A(1, 1, 1), A(2, 2, 2), A(2, 2, 3)]
    order = build(prompts).dfs_order(cache=A(2, 2, 9))
    assert order[0] in (1, 2) and order_cost(order, prompts, A(2, 2, 9)) == 3 + 1 + 1
