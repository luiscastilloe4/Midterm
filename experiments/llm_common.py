"""Piezas compartidas por E3 y E4: prompts de SQuAD tokenizados y órdenes."""
import json
import os

import numpy as np

from src.trie import RadixTrie
from src.workload import load_squad, squad_prompt_text

CACHE = "results/squad_tokens.json"


def build_prompts(client, squad_path, n=200, seed=0):
    """200 preguntas de SQuAD, instrucción al azar entre 3, tokenizadas una vez."""
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            items = json.load(f)
    else:
        rng = np.random.default_rng(seed)
        items = load_squad(squad_path, n, seed)
        for it in items:
            it["instr"] = int(rng.integers(3))
            it["tokens"] = client.tokenize(squad_prompt_text(it, it["instr"]))
        with open(CACHE, "w") as f:
            json.dump(items, f)
    prompts = [np.array(it["tokens"], dtype=np.uint32) for it in items]
    return items, prompts


def orders(items, prompts, seed=0):
    rng = np.random.default_rng(seed)
    n = len(prompts)
    arrival = [int(i) for i in rng.permutation(n)]
    by_doc = sorted(arrival, key=lambda i: (items[i]["doc"], arrival.index(i)))
    lex = sorted(range(n), key=lambda i: prompts[i].astype(">u4").tobytes())
    trie = RadixTrie()
    for i, p in enumerate(prompts):
        trie.insert(p, i)
    return {"llegada": arrival, "por_documento": by_doc, "lexicografico": lex, "dfs": trie.dfs_order()}
