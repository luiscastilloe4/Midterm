"""E1: ahorro de tokens recalculados en lote, por tamaño y por estructura.

Compara 4 órdenes: llegada (línea base), agrupar por documento, sort
lexicográfico y DFS del trie, para n = 100, 1,000 y 10,000 peticiones,
q = 1, 10 y 100 preguntas por documento, con 1 y 3 instrucciones.
"""
import csv

from src.cost import order_cost
from src.trie import RadixTrie
from src.workload import synthetic_prompts

rows = []
for n_instr in (1, 3):
    for n in (100, 1000, 10000):
        for q in (1, 10, 100):
            reqs = synthetic_prompts(n, q, n_instr=n_instr, seed=0)
            prompts = [r.tokens for r in reqs]
            arrival = list(range(n))
            by_doc = sorted(arrival, key=lambda i: (reqs[i].doc, i))
            lex = sorted(arrival, key=lambda i: prompts[i].astype(">u4").tobytes())
            trie = RadixTrie()
            for i, p in enumerate(prompts):
                trie.insert(p, i)
            dfs = trie.dfs_order()
            c = {name: order_cost(o, prompts) for name, o in
                 [("llegada", arrival), ("por_documento", by_doc), ("lexicografico", lex), ("dfs", dfs)]}
            assert c["dfs"] == trie.edge_tokens() == c["lexicografico"]
            row = {"instrucciones": n_instr, "n": n, "q": q, **c,
                   "ahorro_dfs_pct": round(100 * (1 - c["dfs"] / c["llegada"]), 1),
                   "ahorro_por_doc_pct": round(100 * (1 - c["por_documento"] / c["llegada"]), 1)}
            rows.append(row)
            print(row)

with open("results/e1_ahorro.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
