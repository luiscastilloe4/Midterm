"""E3: ¿los tokens recalculados que predice el modelo coinciden con llama.cpp?

Uso:  python -m experiments.e3_validacion_llm ruta/a/dev-v1.1.json
Corre 200 preguntas en orden de llegada y en orden DFS. Antes de cada orden
se manda un prompt "de limpieza" para vaciar la caché. llama.cpp suele
reprocesar al menos 1 token aunque todo esté en caché, así que se espera
una diferencia de hasta 1 token por petición.
"""
import csv
import sys

import numpy as np

from experiments.llm_common import build_prompts, orders
from src.cost import EMPTY, recomputed
from src.llm_client import LlamaClient

client = LlamaClient()
items, prompts = build_prompts(client, sys.argv[1])
rows = []
for name in ("llegada", "dfs"):
    client.complete(np.array([1], dtype=np.uint32))       # vacía la caché
    prev = EMPTY
    for pos, i in enumerate(orders(items, prompts)[name]):
        out = client.complete(prompts[i])
        rows.append({"orden": name, "posicion": pos, "pregunta": i,
                     "predichos": recomputed(prev, prompts[i]), **out})
        prev = prompts[i]
    print(name, "listo", flush=True)

with open("results/e3_validacion.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for name in ("llegada", "dfs"):
    r = [x for x in rows if x["orden"] == name]
    pred = sum(x["predichos"] for x in r)
    real = sum(x["prompt_procesados"] or 0 for x in r)
    ms = sum(x["prompt_ms"] or 0 for x in r)
    print(f"{name}: predichos={pred} medidos={real} prefill_total_ms={ms:.0f}")
