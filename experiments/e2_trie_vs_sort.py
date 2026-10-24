"""E2: trie + DFS contra sort lexicográfico. Mismos tokens; ¿tiempo y memoria?"""
import csv
import statistics
import time
import tracemalloc

from src.trie import RadixTrie
from src.workload import synthetic_prompts


def by_trie(prompts):
    trie = RadixTrie()
    for i, p in enumerate(prompts):
        trie.insert(p, i)
    return trie.dfs_order()


def by_sort(prompts):
    keys = [p.astype(">u4").tobytes() for p in prompts]   # big-endian = orden numérico
    return sorted(range(len(prompts)), key=keys.__getitem__)


rows = []
for n in (100, 1000, 10000):
    prompts = [r.tokens for r in synthetic_prompts(n, 10, n_instr=3, seed=0)]
    for name, fn in (("trie_dfs", by_trie), ("sort_lexicografico", by_sort)):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn(prompts)
            times.append(time.perf_counter() - t0)
        tracemalloc.start()
        fn(prompts)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        row = {"n": n, "metodo": name, "tiempo_mediana_ms": round(1000 * statistics.median(times), 2),
               "memoria_pico_mb": round(peak / 2**20, 2)}
        rows.append(row)
        print(row)

with open("results/e2_trie_vs_sort.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
