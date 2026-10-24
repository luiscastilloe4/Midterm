"""E4: calidad y consistencia. 4 órdenes x 5 corridas con las mismas 200 preguntas.

Uso:  python -m experiments.e4_calidad ruta/a/dev-v1.1.json
Como el orden no cambia los prompts, EM y F1 deben quedar iguales entre
órdenes; el acuerdo mide cuánto varía el texto del LLM entre corridas.
"""
import csv
import sys

import numpy as np

from experiments.llm_common import build_prompts, orders
from src.llm_client import LlamaClient
from src.metrics import agreement, exact_match, f1

RUNS = 5
client = LlamaClient()
items, prompts = build_prompts(client, sys.argv[1])
rows = []
for name, order in orders(items, prompts).items():
    answers = []
    for run in range(RUNS):
        client.complete(np.array([1], dtype=np.uint32))   # vacía la caché
        out = [None] * len(prompts)
        for i in order:
            out[i] = client.complete(prompts[i])["text"]
        answers.append(out)
        em = np.mean([exact_match(out[i], items[i]["answers"]) for i in range(len(items))])
        fs = np.mean([f1(out[i], items[i]["answers"]) for i in range(len(items))])
        rows.append({"orden": name, "corrida": run, "em": round(100 * em, 2), "f1": round(100 * fs, 2)})
        print(name, run, rows[-1], flush=True)
    rows.append({"orden": name, "corrida": "acuerdo", "em": round(100 * agreement(answers), 2), "f1": ""})

with open("results/e4_calidad.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
